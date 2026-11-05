# Reproducing Our Shared Assets

How any member checks that a published Group 1 version under `/data/shared/assets/digital_twin/` loads for them, and rebuilds it from the commit and records its `REPRODUCE.json` names, without anything from the publisher's home or scratch folders.

## Contents

- [1. Prerequisites](#1-prerequisites)
- [2. Check That A Version Loads](#2-check-that-a-version-loads)
- [3. Read The Verdict](#3-read-the-verdict)
- [4. Rebuild A Version](#4-rebuild-a-version)
- [5. Compare The Rebuild](#5-compare-the-rebuild)
- [6. When A Check Fails](#6-when-a-check-fails)

## 1. Prerequisites

- **Your own clone and scratch:** `git-temu login` once, then `git-temu clone` gives `~/jwst_inspect` with the `canonical` remote; `mkdir -m 700 /data/scratch/$USER` gives you a private scratch folder. Never run from `/data/groups/digital_twin`, which is the published copy.
- **Kernel:** `jwst-dt` from the shared Miniforge (`/data/shared/env/miniforge3/envs/jwst-dt/bin/python`); its pins are in `environment/jwst-dt.requirements.lock`.
- **Allocation:** the check composes USD stages, so run it inside a one-slice grant on the interactive tier, as below. Rebuilds of scenes are GPU jobs: a derived release takes minutes on the interactive tier (sections 4.1 and 4.2), and a full pipeline rebuild takes hours and carries a measured plan.

## 2. Check That A Version Loads

```bash
cd ~/jwst_inspect/digital_twin
mkdir -p /data/scratch/$USER/reproduce
srun -p interactive --gres=shard:1 --cpus-per-task=4 --mem=16G \
  python tools/reproduce_shared_asset.py load --out /data/scratch/$USER/reproduce
```

Name deliverables to check only those (`load jwst_inspect_scene roman_inspect_scene`); with none it checks every current version. For each version it:

- **Verifies every file** against the version's `PUBLICATION_MANIFEST.csv` (size and sha256).
- **Composes every top-level USD stage** and lists asset paths that do not resolve for your account. Renderer-native material modules (`DT_REPRODUCE_NATIVE_MODULES`, default the release gate's list) resolve inside the renderer and are not counted.
- **Reads `REPRODUCE.json`:** whether its commit is on `canonical/main` in your clone, whether each pinned input still has its sha256 (the `inputs_bad` column names each one that changed), and whether you can read its run record (a sealed record with its `seal.json` or a folder that seal covers, a completed Slurm job, or a commit; a cancelled job does not count).

It writes one CSV row per version and a sidecar naming your account, your clone's commit and how many tracked files you had modified; a check of record runs from a clean clone. `python tools/build_publication_records.py --load-csv <table> --out-csv <csv> --out-md <md>` turns a check that covers exactly the versions in `/data/shared/assets/CURRENT.csv` into the publication records, and refuses one taken before a newer version became current.

## 3. Read The Verdict

- **REPRODUCIBLE:** every file matches, every stage resolves, and the reproduction names a commit on main, inputs that still match and a run record you can read.
- **LOADS:** you can use the version, but it carries no complete reproduction record yet. `jwst-asset-publish scan <version directory>` names what the publication gate still refuses in it.
- **FAILS:** a file does not match its manifest or a stage references something you cannot resolve. Report it with the row; do not work around it with a private copy.

## 4. Rebuild A Version

```bash
python tools/reproduce_shared_asset.py entry jwst_inspect_scene
```

prints the commit, the command and the environment the version's `REPRODUCE.json` names. Run that command from your own clone, checked out at that commit in a separate worktree so your branch is untouched:

```bash
git fetch canonical
git worktree add /data/scratch/$USER/reproduce/<deliverable>_<commit8> <commit>
cd /data/scratch/$USER/reproduce/<deliverable>_<commit8>/digital_twin
```

- **Submit from a login shell:** Always submit `sbatch` rebuild jobs from a clean login shell, never from inside an editor job (such as a VS Code / Jupyter session job) or another Slurm allocation. A batch job submitted from inside an existing job inherits that job's CPU binding and its container steps are refused with "CPU binding outside of job step allocation" (observed in drill job 24915). Check that `echo $SLURM_JOB_ID` is empty before running `sbatch`.
- **Bundles and syntheses** (for example `rasterized_arm`) rebuild in minutes without a GPU plan.
- **Scenes, flight stages and the observatory** rebuild through `sbatch/run_pipeline.sbatch` or their guide; on `batch` they need a measured plan (`jwst-gpu-plan template`), and a first run belongs on the interactive tier to measure it. Book them in the recurring windows (`docs/reports/gpu_throughput/recurring_windows.md`).

### 4.1 The JWST Scene V4 Command

`jwst_inspect_scene` v4 is v3 with the primary-mirror frill pieces and the centre wrap rebound from silver to black Kapton MLI (D-apmc5-826), derived by the scene-derived-release recipe at commit `b804108873d7b094e972db2b6f11cbdf2f44b832`. This is the entry point its `REPRODUCE.json` records, run as written on twelve slices, the member per-job ceiling, from a login shell; the interactive tier needs no GPU plan for a job of three hours or less:

```bash
cd ~/jwst_inspect && git fetch canonical
git worktree add /data/scratch/$USER/reproduce/jwst_inspect_scene_b8041088 b804108873d7b094e972db2b6f11cbdf2f44b832
cd /data/scratch/$USER/reproduce/jwst_inspect_scene_b8041088/digital_twin
A=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment scene_derived_release_v1 --input /data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3/PUBLICATION_MANIFEST.csv | tail -1)
DT_SDR_SOURCE=/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3 \
DT_SDR_SOURCE_NAME=jwst_inspect_scene_v3 \
DT_SDR_RELEASE_NAME=jwst_inspect_scene_v4 \
DT_SDR_TARGET=jwst \
DT_SDR_CORRECTION=rebind \
DT_SDR_REBIND_SPEC=config/targets/jwst/derived_frill_black_v1.yaml \
DT_ATTEMPT_ROOT="$A" \
sbatch -p interactive --gres=shard:12 --time=00:30:00 -o "$A/logs/dt-scene-derive_%j.out" sbatch/run_scene_derived_release.sbatch
```

- **Grant:** twelve slices buy 35,160 MiB, which holds the recipe's five capture workers at its 6,800 MiB each (`DT_SDR_CAPTURE_WORKERS`, `DT_SDR_REQUIRED_MIB`); on `batch` the same job needs a measured plan.
- **Drill:** job 28870 ran this command on October 29 in 7 min 0 s and wrote `$A/outputs/package/jwst_inspect_scene_v4`; section 5's comparison found all 459 manifest files present and every deterministic file identical, and its view comparison equals the publisher's run (tag change 0.3813, replay 0.0233 levels, depth 0 m over 36 views). Sealed record: `records/runs/reuse_reproduction/scene_derived_release_v1__20261029T182522Z__apmc5__be531e`.
- **Publisher's run:** `records/runs/reuse_reproduction/scene_derived_release_v1__20261029T025218Z__apmc5__f35915`.

### 4.2 The Roman Scene V5 Command

`roman_inspect_scene` v5 is v4 with every release MDL detail normal map tagged raw (D-apmc5-702, D-apmc5-704), derived at commit `2f237afa6a7568151342d51020a4177859a6f4ea`:

```bash
cd ~/jwst_inspect && git fetch canonical
git worktree add /data/scratch/$USER/reproduce/roman_inspect_scene_2f237afa 2f237afa6a7568151342d51020a4177859a6f4ea
cd /data/scratch/$USER/reproduce/roman_inspect_scene_2f237afa/digital_twin
A=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment scene_derived_release_v1 --input /data/shared/assets/digital_twin/roman_inspect_scene/versions/v4/PUBLICATION_MANIFEST.csv | tail -1)
DT_SDR_SOURCE=/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4 \
DT_SDR_SOURCE_NAME=roman_inspect_scene_v4 \
DT_SDR_RELEASE_NAME=roman_inspect_scene_v5 \
DT_SDR_TARGET=roman \
DT_ATTEMPT_ROOT="$A" \
sbatch -p interactive --gres=shard:12 --time=00:30:00 -o "$A/logs/dt-scene-derive_%j.out" sbatch/run_scene_derived_release.sbatch
```

- **Drill:** job 28871 ran this command on October 29 in 13 min 50 s, five of them sharing the card with the JWST drill; all 453 manifest files are present and every deterministic file is identical. Its tag change matches the publisher's run (6.9990 against 6.9993 levels), while its replay differs more (0.0254 against 0.0111 levels) and five of its twelve views show a derived-against-source depth difference of up to 0.0514 m on under 1 percent of pixels, where the publisher's run, at six workers on fourteen slices, showed none. Sealed record: `records/runs/reuse_reproduction/scene_derived_release_v1__20261029T182523Z__apmc5__d476e6`.
- **Publisher's run:** `records/runs/reuse_reproduction/scene_derived_release_v1__20261026T030128Z__apmc5__3574ad`.
- **Earlier full rebuilds:** the full-pipeline replay drills are `findings/g1_19_jwst_replay_drill_finding.md` (request 200) and `findings/g1_19_roman_replay_drill_finding.md` (sealed attempt `target_build_v1__20261021T014909Z__sdaingade__001f91`).

## 5. Compare The Rebuild

Compare your output against the published manifest, file by file:

```bash
python tools/compare_rebuilt_package.py --published /data/shared/assets/digital_twin/<deliverable>/versions/<version> --rebuilt <your output directory> --out /data/scratch/$USER/reproduce/compare_<deliverable>
```

It writes `comparison.json` and `comparison.csv`: each manifest file as identical, differing or missing, by kind, with the differing lines of a text file. It exits non-zero when a file is missing or a deterministic file differs; the records a publisher writes at staging are not required of a rebuild, and a text layer whose only differing lines set a declared provenance attribute (`DT_REPLAY_PROVENANCE_KEYS`, by default the commit pin `physics:massBudgetPath` and the building attempt's `physics:sourceScene`) is listed under `provenance_differing` and does not fail.

Deterministic files (contracts, tables, programs, bundles) reproduce byte for byte. Rendered pixels are compared under the frozen tolerances the owning analysis states, never for byte identity. A `REPRODUCE.json` may differ only in its free-text `note`.

## 6. When A Check Fails

- **A reference into someone's scratch or home:** the version was assembled from an attempt that was never sealed. It cannot be fixed by copying the file; the owning card rebuilds the version from sealed inputs.
- **A run record you cannot read:** the record is missing its seal or sits outside the group records; report it to the record's custodian.
- **A commit not on main:** the version was published before its request merged; the administrator's `jwst-asset-publish rescan` refreshes that state once it has.
