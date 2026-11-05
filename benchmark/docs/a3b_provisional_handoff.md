# Provisional A3b handoff and B1 preparation

## Scope and agreement

Proceed with a concrete sample first; Group 3 reviews the proposed contract after receiving it. Prior receiver agreement is not a prerequisite to building, self-checking or submitting the package for publication.

This profile is **a3b_independent_views_v0_provisional**. It reuses the merged A3 observation-candidate and independent-view temporal contracts. It is not PR #52's timed mission packet, does not alter that packet's validator, and does not wait for #52 to merge. No prediction is invented: pose/damage inference and real episodes are outside this sample.

Images are available; sensor time is unknown. Each sample pairs an RGB observation with an independent-view temporal sidecar. The sidecar's not_emitted channel refers to a timed stream, not to whether an image file exists. Group 3 can propose a revised wrapper after inspection.

## Deliverable

One self-contained directory holds ten RT images from the selected published-scene inspector-camera batch, samples.json, versioned contracts/registers, pinned inspector YAML/mapping, source mappings and original checkpoint sidecars, a SHA256 manifest, receiver checker and README. RT is a proposed selection; PT can be packaged separately with --renderer pt. Neither is approved by packaging alone.

Only decoded RGB pixels are candidate model features. Calibration, routing, original paths, hashes and scene provenance stay outside model tensors. We do not distribute perfect-depth/segmentation/truth-pose data as observations. Audit checkpoints list hashes of original artifacts; those other artifacts are not included.

Build against a completed source run. Verify its checkpoint hashes and nominal/schema reports; preserve the original generation identity separately from the packaging commit. The package does not depend on access to the original private paths. It uses saved images, not regenerated ones.

## Build and self-check

Run under a CPU Slurm allocation with the existing jwst-dt environment (Pillow/jsonschema/PyYAML; no installation):

~~~bash
python benchmark/src/experiments/a3b_handoff.py build \
  --repo "$PWD" \
  --attempt /data/scratch/chuang/benchmark/a3_draft/inspector-confirm-20260921-1 \
  --output /data/scratch/chuang/benchmark/a3b_handoff/UNIQUE \
  --renderer rt

python benchmark/src/experiments/a3b_handoff.py check \
  --bundle /data/scratch/chuang/benchmark/a3b_handoff/UNIQUE \
  --receipt /data/scratch/chuang/benchmark/a3b_handoff/self-check-UNIQUE.json \
  --purpose producer_self_check
~~~

The output directory must be new. Receipts must be outside the immutable input directory. The checker verifies every listed byte, loads all ten PNGs, checks dimensions/encoding/calibration identity, validates observation and untimed profiles, and verifies source/checkpoint linkage. No brightness, quality or repeatability measurement runs.

## Group 3 smoke

After the administrator publishes the package, Group 3 runs the same check with --purpose receiver_smoke and --expected-manifest set to the delivered manifest SHA256. Use the checker from reviewed source, or authenticate the bundle against the delivered manifest hash before running its included code.

A receipt records the actual Unix actor/groups, scheduler job, checker hash, command, package/manifest identity and verdict. A Group 2 run never counts as Group 3 consumption. The command tests loading and mapping, not a policy model. Group 3's own adapter/inference integration is separately identified if used.

Return the receipt plus requested changes to the proposal (renderer, packet keys, calibration access, missing-time representation). Receipt status and agreement are distinct: a successful load does not itself approve the contract.

## Publication

Submit the completed directory using jwst-asset-publish request --group benchmark --source <bundle> --name <versioned-name>. This requests administrator publication into /data/shared/assets/benchmark/<name>; it is not publication itself. Record the request ID, eventual publication receipt and Group 3 access confirmation. The private scratch package is not an accessible cross-group handoff until publication/access is established.

## B1 preparation in parallel

Arturo owns B1 / G2-02; Crystal reviews it. Prepare without waiting for the A3b agreement:

1. Pin source commit, scene, camera/render settings, environment, seed rule and required-output profile.
2. Declare the scientific payload versus run-log/provenance boundary and comparison method before the runs. Hashes verify saved artifact integrity; equality across independent regenerations is a different test.
3. Specify two independent 1,000-frame full-output attempts, separate output roots, unique IDs and checkpoint/restart evidence; report throughput and bytes/frame.
4. Inspect existing repeatability evidence before scheduling the full campaign. Current alignment G2-02 retains an exact-byte scientific-payload gate. Chloe reported pixel nondeterminism; treat it as an unresolved repeatability issue, not an image-quality failure.
5. If exact bytes cannot be reproduced, record failure against the current bar and obtain the formal decision before changing it. Do not silently introduce a tolerance or declare B1 passed.

G2-02 references G2-01 as a dependency, and G2-01 acceptance includes the receiving smoke. Preparation can run in parallel; A3b and B1 completion must retain their actual pending evidence. No new full GPU batches are launched by this handoff tool.

## Prepared handoff evidence

- Tooling commit: 90693a3; built from canonical main 55cbf00, independent of unmerged PR #52.
- CPU6383: full 62-test suite passes, including relocatable bundles, corruption, forbidden inputs and fabricated-time rejection.
- CPU6384: real ten-frame package build and producer self-check COMPLETED 0:0; 32 sample files verified, no new rendering or quality assessment.
- Source: selected inspector-confirm-20260921-1 batch, GPU6245. First ten RT images; original generation source 0159405, 2464x2056.
- Publication request: 20260922T214656Z-benchmark-a3b_independent_views_v0_20260922-04b266f2; 36 files / 5,900,072 bytes.
- Proposed published root: /data/shared/assets/benchmark/a3b_independent_views_v0_20260922/. Pending administrator publication; this is not yet a verified Group 3-accessible location.
- Sample manifest SHA256: 0900a04bbb167049ac1f0a4a071a15e706aa55b111d97716eacee28a29c1fbfb.
- Producer receipt is bundled alongside sample/, not written into its immutable manifest.
- Group 3 receipt, access confirmation and final contract agreement remain pending. No A3b completion is claimed.

## Existing notebook demonstration

The existing notebooks/diagnostics/a3_contract_smoke.py includes section 6.1. Set A3B_HANDOFF_BUNDLE to the package's sample/ directory and A3B_EXPECTED_MANIFEST_SHA256 to its recorded manifest hash. Without the bundle setting the section explicitly reports not_run.

For the prepared sample, combine those settings with A3_REVIEW_ATTEMPT pointing to inspector-confirm-20260921-1 and A3_INSPECTOR_SPEC pointing to the published inspector YAML, then submit the existing a3_contract_notebook.sbatch wrapper with a fresh output directory. This rechecks saved frames without generating another batch.

The section invokes the existing checker, displays ten image/time/source mappings, pinned calibration, three preview thumbnails and a new producer receipt. It records the manifest, checker and receipt hashes. Previewing pixels is not image-quality assessment. Group 3's own check and contract agreement remain pending.

## PR review corrections

The checker loads bundled Python source without creating bytecode caches. Repeated checks must preserve every bundle byte. Calibration is recomputed from the pinned inspector YAML using the same conversion helper as generation; focal lengths, intrinsics, apertures, clipping, exposure and other source-derived mapping fields must match. This checks the declared specification, not physical camera accuracy.

The earlier package and notebook above predate these corrections and must not be used as evidence for the corrected checker. Rebuild into a new immutable directory. The third review finding and integration onto main after PR #52 merges are deferred; this PR remains WIP.

Correction evidence at code commit 97efc2f: CPU6398 completed 0:0 with 37 A3/A3b tests passing. A fresh ten-image package passed three bundled CLI checks with PYTHONDONTWRITEBYTECODE unset; all 33 manifested files and the manifest stayed unchanged, with no __pycache__ directory. Rehashed negative or incorrect focal lengths, intrinsics, aperture, clipping, exposure and rate mappings were rejected.

Fresh local evidence: /data/scratch/chuang/benchmark/a3b_handoff/review-fixes-20260922/ (sample/, three producer receipts and repeated-checks.json). Manifest: e14b372e60a40a06b35d59187d9cd84c59935c9cbc5373b453288c181aa300d2. This replacement has not been submitted for publication; the earlier publication request does not contain these fixes. No new render, image-quality check or Group 3 acceptance is claimed.
