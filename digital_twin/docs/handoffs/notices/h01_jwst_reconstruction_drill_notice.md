# H-01 Notice: JWST Scene V2 Receiving Index

Our Group 1 notice under handoff H-01 for task card G1-19: what consumers of `jwst_inspect_scene` v2 can now verify about its reconstruction, how to check it in their own clone, and what the drill still has to show. The full finding is `docs/findings/g1_19_jwst_reconstruction_drill.md`.

## Contents

- [1. Recipients](#1-recipients)
- [2. Package And Digest Pins](#2-package-and-digest-pins)
- [3. What Is Established](#3-what-is-established)
- [4. Receiving Test](#4-receiving-test)
- [5. What Is Still Open](#5-what-is-still-open)

## 1. Recipients

- **Card reviewer:** Seema Kavatkar (`skavatkar`), receiving the JWST replay on October 16.
- **Consumers:** the Benchmark and Autonomous Inspection groups, who read the release.
- **Disposition:** Arthur Perotti (`apmc5`), delivery owner.
- **Author:** Swapnil Daingade (`sdaingade`), G1-19 owner (D-sdaingade-004).

## 2. Package And Digest Pins

- **Release:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/`, root `jwst_inspect_scene_v2.usda`, sha256 `e62838b7016d0f4e31fd7814388bcdac6945cd8f6c0e6283c6ebbb36d82b6989`; `asset_manifest.csv` lists 456 files.
- **Raw inputs:** pinned by sha256 in the release's `REPRODUCE.json`: the starmap, NASA's Model A geometry and shading network, and the `color_0C0C0C.exr` texture under `/data/shared/raw`.

## 3. What Is Established

- **Rebuild:** the GATE-09 reconstruction at canonical main (attempt `b9880e`, by the publishing account) reproduces the root byte for byte; 15 of 16 deterministic files are identical and `layers/physics_v1.usda` differs only on its two declared provenance lines.
- **Checks:** release gate GATE-01 to GATE-09 and 9 of 9 acceptance dimensions pass, and the 5 named checks pass; mission contract v1.3 leaves the JWST entry unchanged, so the verdicts stand.
- **Clean clone:** a fresh clone of main on October 14 materializes all 209 Git LFS files of the package with none left as a pointer.
- **Scope:** a same-workstation reproduction by the publishing account; not a second-machine result.

## 4. Receiving Test

In your own clone, on the `cpu` partition:

```bash
cd ~/jwst_inspect/digital_twin && sbatch -p cpu -J g1-19-receive --wrap 'PYTHONPATH=src /data/shared/env/miniforge3/envs/jwst-dt/bin/python -m pytest -v -p no:cacheprovider tests/test_jwst_reconstruction_drill.py'
```

It re-hashes the declared raw inputs, reads both comparison records, checks the manifest count and root digest, and runs the five named checks on the published release; it passed 4 of 4 in job 15487 (`records/runs/reuse_reproduction/snapshots_20261014/g1_19_receiving_check`). If a check fails in your clone, send the failing test and its log to the G1-19 owner.

## 5. What Is Still Open

- **The drill:** a rebuild by an account that did not publish v2, from a clean checkout at the commit `REPRODUCE.json` records, per `research/studies/reuse_reproduction/protocols/jwst_replay_drill_v1.md`; the command the scheduler now accepts and the three additions the recorded command needs at its commit (a measured plan, six slices and the browser path) are in sections 6 and 7 of the finding.
- **Renders:** the rebuild's rendered buffers are counted, not judged; no golden set judges them.
- **Roman:** the Roman replay follows on October 23.
