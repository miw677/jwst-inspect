# Vendored sources

Files copied from other groups so that this package does not change when their repositories do. Each file was first
committed byte-for-byte; later commits on this branch hold our changes, so `git log -p -- <file>` shows them.

| Path here | Source | SHA-256 at copy | Status |
| --- | --- | --- | --- |
| `factory/__init__.py` | Group 2 benchmark release `30ed5c82`, `src/generation/factory/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | unchanged (empty) |
| `factory/replicator.py` | same release, `src/generation/factory/replicator.py` | `5ff1f94fed37dd4d66532ba1eff18a7544a96900780307c8e30d97a2ac6a2009` | unchanged |
| `factory/class_labels.py` | same release, `src/generation/factory/class_labels.py` | `895377f8c69cc7b26388313dba8d26a134d8a7292028824e6c27fee9e6394f83` | unchanged |
| `raster/nvdiffrast_capture.py` | Group 1 rasterized arm v1, `programs/nvdiffrast_capture.py` (equal to `digital_twin/src/programs/nvdiffrast_capture.py`) | `8735ba74582ee9d867039f0b5d3256dc9720df219e5d2f54a9b12623d79ca7b6` | modified to g3-raster-v1 (`model()['changes_from_arm_v1']`); original long lines kept for a reviewable diff |
| `models/metrics.py` | Group 2 release `30ed5c82`, `src/perception/metrics.py` | `ca0274b8654876d510a3ac5f8b9a0e5533d96f3c2f9a59603f55298fd33655d9` | never modified (Group 2 scorer) |
| `models/group2_nets.py` | Group 2 release `30ed5c82`, `src/perception/perception_baseline.py` (sha256 `4b9bc533...`) lines 846-868 (`conv`, `UNet`) and 871-904 (`DeepLabR50`) | n/a (extract) | extracted; `DeepLabR50` drops the backbone-weights branch (lines 888-901), so building it does no file I/O; attribute names unchanged; equality with the reference source is tested locally, and with the imported release trainer and the six checkpoints on the workstation |
| `reference/frozen_raster.py` | Group 2 release `30ed5c82`, `src/generation/factory/frozen_raster.py` | `134993c9654b8ec6d9cabb80758c3482aa07beaefb4feb7b1c1abe8e1c934322` | reference only, not imported |
| `reference/perception_baseline.py` | Group 2 release `30ed5c82`, `src/perception/perception_baseline.py` | `4b9bc533c866a9d120f05a1c310aa0702968978bc369149402c5e2a26bf85b4b` | reference only, not imported |

Release paths:
- Group 2: `/data/shared/source/jwst_inspect/releases-benchmark/30ed5c82315bd79a191e4bb8b336147e0bb29cc7/benchmark/`
- Group 1: `/data/shared/assets/digital_twin/rasterized_arm/versions/v1/`

Notes:
- Live capture does not load `factory/replicator.py`. It runs the runtime-snapshot Factory `e5826747…` (the default
  `capture.factory_root`, and the only digest `interface/group2/group2_capture.py` accepts, `FACTORY_SHA256`).
  The vendored copy (`5ff1f94f…`) is that file plus one opt-in method, `begin_frozen_raster` (lines 1315-1337), which
  the capture adapter never calls; the adapter's import hook allows only `factory.class_labels`. So the snapshot
  renders the same RT/PT/GT code, and the copy here documents it. The 15 sources of 2026-10-22 rendered with
  `5ff1f94f` through Codex's uncommitted adapter (its `FROZEN_FACTORY_SHA256`, so their frames record that digest);
  collection flights from this package use the default snapshot and record `e5826747`.
- `reference/` files document where our models and Raster driver came from. `perception_baseline.py` runs side effects
  at import time (POSIX-only modules, shared output paths, MLflow); `frozen_raster.py` requires Group 1 publication
  hashes and one subprocess per frame. Neither is on a run path.

## Temu-only changes to shared Group 3 code

`launchers/` and `interface/` follow the GitLab `jwst_code`. This branch adds the segmentation collection hooks
there; both flags are off by default (no run-config field, no Dashboard or CLI option). With them off a flight takes
the same code paths and writes the same `telemetry.csv`, `episodes.csv`, `propellant_ledger.csv`, `gate.json` and
`inspection_tasks.json`; `manifest.json` lists the two new arguments (the recorder saves every launcher argument), and
its `source_sha256` changes with the code as for any edit. A GitLab-to-Temu sync replaces these files, so re-apply the
lines below (or upstream them first); the routing and hook tests named here fail when they are lost.

| File | Change |
| --- | --- |
| `launchers/run_autonomous.py` | `--exit-after-flight` (a visualized run closes Isaac after its episodes) and `--group2-source-export DIR` (requires the first); `and not args.exit_after_flight` in the `interactive` condition; `require_export_settings` from `G2_benchmark/capture/flight_export.py` refuses an unusable collection launch before Kit starts |
| `interface/isaac/isaac_simulation_adapter.py` | `_IsaacFlightRun.source_export`; created in `prepare()` right after the capture, only with `--group2-source-export`; `add_frame` after each automatic capture in `on_step_start()`, before the region flow; `exit_after_flight` returns no manual controls in `_create_manual_controls` |
| `interface/cli_runtime.py` | both flags in `NATIVE_DIAGNOSTICS`, so `run_cli` neither lists nor forwards them |
| `tests/launchers/test_run_autonomous.py`, `tests/interface/isaac/test_isaac_simulation_adapter.py` | routing, pre-start refusal, CLI refusal, manual-control, export-off import and hook-order tests |
