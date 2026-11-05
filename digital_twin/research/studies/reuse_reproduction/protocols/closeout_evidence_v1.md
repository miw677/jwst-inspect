# Close-Out Evidence Protocol V1

We draw the evidence figures for our September 25 close-out and recompute, from the bytes each figure shows, the check the figure stands for. The protocol serves task card G1-28 and carries figures for G1-11S, G1-18, G1-07 and G1-25, G1-06 and G1-14, G1-21, G1-23, G1-24 and G1-03. It renders nothing: every input is a published package, a sealed record or a named gate run.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

Each close-out claim reproduces from its own evidence with the project's own checks: the adopted glare tolerance is what the validity rule selects from the scored runs, the regression suite's cases come out as designed, the published Roman v0.2 root is self-contained and renders the certified frames, the JWST release rendered from its packaged root passes its gate with every frame paired, the frozen contracts validate as shipped, and every recorded step of the v6 survey keeps the policy clearance from every target mesh box.

## 2. Conditions

- **Inputs:** the paths in `config/experiments/closeout_evidence_v1.yaml` and every file the run reads beneath them, listed in the run's `tables/inputs.csv`. A file is digested by its sha256. A frame set the checks compare (each gate run's packaged release frames, certified frames and certified repeat) is digested by the sorted listing of its relative paths, sizes and file digests, as the evidence index digests a directory. A package is digested by its own manifest (`PUBLICATION_MANIFEST.csv`, or `asset_manifest.csv` for a release that carries no publication manifest).
- **Glare tolerance:** the sealed derivation `glare_gate_tolerance_v3.json` and the sealed owner ladder of attempt 1826ca. The derivation tool's own `validity` rule (`tools/derive_glare_tolerance.py`) is re-applied to every scored run's sealed launch reports.
- **Regression suite:** the published suite validation and golden set, read as published.
- **Packages:** `dtlib.composition.package_escapes` over each published Roman root, with the release gate's external roots and native modules; `dtlib.glare.frame_equivalence` over the gate run's release frames, certified frames and certified repeat.
- **JWST gate:** the release gate run at the package self-containment definition named by `CLOSEOUT_JWST_GATE_RUN`, read after it ends.
- **Contracts:** `dtlib.mission_contract.validate` and `dtlib.fault_registry.validate` on the committed files, with the handoff bundle's copies of the mission contract, the pixel footprint and the fault registry compared byte for byte.
- **Clearance:** the published G1-03 trajectory in the release target frame, every row in full mode, measured on the device against the axis-aligned box of every visible mesh of the published release, less the inspector's radius about its body origin from the contract. The box distance is a lower bound on the mesh distance, so the measured clearance is conservative; it is independent of the audit's segment test and must agree with its verdict, and in full mode its closest approach must equal the run of record's `path_scope.json` within `CLOSEOUT_CLEARANCE_AGREEMENT_TOL_M`. The gate's own term is measured beside it: the gate expands every box by the margin the run of record states along each axis, so its closest approach is the per-axis distance to the nearest box, which must exceed the margin and in full mode equal the record's; the reach of the expanded boxes from the zone centre, recomputed from the boxes, must equal the record's in both modes and lie inside the standoff shell.
- **Device:** a shard grant; the frame differences and the distances run with CuPy on the granted device.

## 3. Metrics

- **Glare:** tolerance per scored run, validity, slowest shader warmup, adopted tolerance, ladder rate and tolerance by owner count.
- **Suite:** views per verdict per case, each view's repeat floor over the frozen ceilings.
- **Packages:** escapes per release, frames identical to certified, largest difference against certified and of the certified repeat.
- **JWST:** acceptance counts, frames paired, largest difference against certified and of the certified repeat, frames within their own repeat and the largest excess over it, and per-view mean, 99th percentile and maximum absolute luma difference for the montage preset, whose colour scale clips at the largest 99th percentile and says so.
- **Contracts:** scenario states, footprint and resolvable size by range, fault families by group and injection status.
- **Clearance:** minimum clearance, its time and nearest mesh, the components nearest the path, the gate's per-axis closest approach and headroom over its margin, and the gate's reach from the zone centre.

## 4. Acceptance

- **CE-01:** every input is digested, files by sha256, frame sets by listing and packages by their manifests, and every figure carries its sidecar.
- **CE-02:** the adopted tolerance is the largest over the admitted runs; the derivation tool's rule, re-applied, reproduces every recorded verdict, warmup and launch count; and the refused runs are exactly those over the warmup limit, in both directions.
- **CE-03:** every suite validation case comes out as designed.
- **CE-04:** the published Roman v0.2 root has no escape and every v0.2 frame equals its certified frame within the certified repeat.
- **CE-05:** the JWST gate is green and every shipped frame has its certified pair. How many packaged-root frames equal their certified frame within that render's own certified repeat, and the largest excess over it, are recorded, not required, because the gate's glare verdict rests on its estimator (GATE-06), not on frame equality.
- **CE-06:** the mission contract validates with every scenario instantiable, the bundle copies equal the committed files, and the fault registry validates.
- **CE-07:** the minimum clearance over every recorded step exceeds the policy clearance, agreeing with the audit's PASS; every step lies outside the gate's expanded boxes; both closest approaches and the gate's reach agree with the run of record's path scope, and the reach lies inside the standoff shell; and the run of record's negative control failed, its standoff control cleared and its standoff bound exceeds the policy clearance.

## 5. Evidence

- The executed notebook and its exports land as a proof set under `docs/notebooks/` with the figures and their sidecars; the terminal attempt is sealed under `records/runs/reuse_reproduction/<attempt_id>/` through the custody workflow.
